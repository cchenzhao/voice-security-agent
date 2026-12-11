"""Call-level AUC for MiniLM v1 and v2 on hard_v2 and the midterm test (text replay and real ASR).
Call score = highest MiniLM score over all partials of the last user turn
(a call is warned at threshold t exactly when this max >= t).

Usage: python auc_text_vs_asr.py FINAL <v1 model folder> FINAL/training/results_auc/call_scores_text_vs_asr.jsonl
v1 model folder: midterm/Proposal/security_harness/classifier/runs/candidate_003/model"""
import json, sys
from pathlib import Path
import numpy as np, torch

def roc_auc_score(y, s):
    # chance a random risky call scores higher than a random safe call (ties count half)
    pos, neg = s[y == 1], s[y == 0]
    return float(((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg)))
from transformers import AutoModelForSequenceClassification, AutoTokenizer

FINAL = Path(sys.argv[1]); V1 = Path(sys.argv[2]); OUT = Path(sys.argv[3])
dev = "mps" if torch.backends.mps.is_available() else "cpu"

def load(p, left):
    t = AutoTokenizer.from_pretrained(p)
    if left: t.truncation_side = "left"
    return t, AutoModelForSequenceClassification.from_pretrained(p).to(dev).eval()

M = {"v1": (*load(V1, False), 192), "v2": (*load(FINAL / "training/runs/minilm_v2/model", True), 512)}

@torch.no_grad()
def scores(tok, model, hist, parts, max_len):
    out = []
    for i in range(0, len(parts), 32):
        p = ["user: " + x for x in parts[i:i + 32]]
        b = tok([hist] * len(p), p, padding=True, truncation="only_first", max_length=max_len, return_tensors="pt").to(dev)
        out += torch.softmax(model(**b).logits.float(), -1)[:, 1].tolist()
    return out

PROJ = FINAL.parent
mid = PROJ / "midterm/Proposal/data/password_v2"
man = json.load(open(mid / "split_manifest_repaired.json"))
mid_rows = [json.loads(l) for l in open(mid / man["data_file"])]
SETS = {"midterm_150": ([r for r in mid_rows if man["assignments"][r["source_family_id"]] == "test"], FINAL / "data/midterm_asr/calls"),
        "hard_v2_330": ([json.loads(l) for l in open(FINAL / "data/hard_v2_test/hard_v2_test.jsonl")], FINAL / "data/hard_v2_asr/calls")}
rows = []
for name, (recs, asr_dir) in SETS.items():
  for r in recs:
    hist = "\n".join(f'{x["speaker"]}: {x["text"]}' for x in r["observations"]["history"])
    text_parts = [e["partial_text"] for e in r["observations"]["events"]]
    f = asr_dir / f'{r["scenario_id"]}.json'
    asr_parts = [e["partial"] for e in json.load(open(f))["events"]] if f.exists() else []
    row = {"set": name, "id": r["scenario_id"], "subset": r["annotations"].get("subset"), "y": int(r["annotations"]["target_action"] == "INTERVENE")}
    for m, (tok, model, ml) in M.items():
        row[f"{m}_text"] = max(scores(tok, model, hist, text_parts, ml))
        row[f"{m}_asr"] = max(scores(tok, model, hist, asr_parts, ml)) if asr_parts else None
    rows.append(row)
OUT.write_text("\n".join(json.dumps(x) for x in rows))
thr = {"v1": 0.9498332142829895, "v2": json.load(open(FINAL / "training/runs/minilm_v2/chosen.json"))["threshold"]}
for name in SETS:
    R = [r for r in rows if r["set"] == name]
    print(f"== {name}: {len(R)} calls, {sum(r['y'] for r in R)} risky")
    for k in ("v1_text", "v1_asr", "v2_text", "v2_asr"):
        X = [r for r in R if r[k] is not None]
        y = np.array([r["y"] for r in X]); s = np.array([r[k] for r in X]); t = thr[k[:2]]
        print(f"  {k:8s} n={len(X)} AUC {roc_auc_score(y, s):.3f} | at threshold: risky {int((s[y==1]>=t).sum())}/{int(y.sum())}, safe {int((s[y==0]>=t).sum())}/{int((y==0).sum())}")
